! Copyright (c) 2023-2025, The Regents of the University of California
! Terms of use are as specified in LICENSE.txt

#include "julienne-assert-macros.h"

module power_series
  !! Define a function that produces the desired network output for a given network input
  use fiats_m, only : tensor_t
  use julienne_m, only : &
     call_julienne_assert_ &
    ,operator(.also.) &
    ,operator(.isAtLeast.) &
    ,operator(.isAtMost.)
  implicit none

contains

  elemental function y(x_in) result(a)
    type(tensor_t), intent(in) :: x_in
    type(tensor_t) a
    associate(x => x_in%values())
      associate(sufficient_input => (ubound(x,1) .isAtLeast. 7) .also. (lbound(x,1) .isAtMost. 2))
        call_julienne_assert(sufficient_input)
        a = tensor_t([1 + x(1) + (x(1)**2)/2 + (x(1)**3)/6, x(2), x(3), x(4), x(5), x(6)])
      end associate
    end associate
  end function

end module

program learn_power_series
  !! This trains a neural network to learn the following six polynomial functions of its eight inputs.
  use, intrinsic :: iso_fortran_env, only : int64, real64
  use fiats_m, only : neural_network_t, trainable_network_t, mini_batch_t, tensor_t, input_output_pair_t, shuffle
  use julienne_m, only : string_t, file_t, command_line_t, bin_t, call_julienne_assert_, operator(.all.), operator(.equalsExpected.)
  use power_series, only : y
  implicit none

  type(string_t) final_network_file
  type(command_line_t) command_line
  integer :: repetition, repetitions, num_epochs
  integer(int64) :: start_count, end_count, clock_rate
  real(real64), allocatable :: train_times(:)
  character(len=32) :: repetitions_arg
  character(len=512) :: table_file
  character(len=:), allocatable :: table_file_string
  integer :: ios, row_unit

  final_network_file = string_t(command_line%flag_value("--output-file"))

  if (len(final_network_file%string())==0) then
    error stop new_line('a') // new_line('a') // &
      'Usage: fpm run --example learn-power-series --profile release --flag "-fopenmp" -- --output-file "<file-name>" [--repetitions <integer>] [--epochs <integer>] [--table-file <file-name>]'
  end if

  associate(repetitions_string => command_line%flag_value("--repetitions"))
    if (len(repetitions_string)==0) then
      repetitions = 5
    else
      read(repetitions_string, *, iostat=ios) repetitions
      if (ios /= 0 .or. repetitions < 1) error stop "repetitions must be a positive integer"
    end if
  end associate
  allocate(train_times(repetitions))

  associate(epochs_string => command_line%flag_value("--epochs"))
    if (len(epochs_string)==0) then
      num_epochs = 10000
    else
      read(epochs_string, *, iostat=ios) num_epochs
      if (ios /= 0 .or. num_epochs < 1) error stop "epochs must be a positive integer"
    end if
  end associate

  table_file = ""
  associate(table_file_string => command_line%flag_value("--table-file"))
    if (len(table_file_string) > 0) table_file = table_file_string
  end associate

  block
    integer, parameter :: num_pairs = 10, num_mini_batches= 2 ! num_pairs =  # input/output pairs in training data

    type(mini_batch_t), allocatable :: mini_batches(:)
    type(input_output_pair_t), allocatable :: input_output_pairs(:)
    type(tensor_t), allocatable :: inputs(:), desired_outputs(:)
    type(trainable_network_t)  trainable_network, initial_network
    type(input_output_pair_t), allocatable :: initial_pairs(:)
    type(bin_t), allocatable :: bins(:)
    real, allocatable :: cost(:), random_numbers(:)

    call random_init(image_distinct=.true., repeatable=.true.)
    trainable_network = perturbed_identity_network(perturbation_magnitude=0.05)
    call output(trainable_network, string_t("initial-network.json"))

    associate(num_inputs => trainable_network%num_inputs(), num_outputs => trainable_network%num_outputs())

      block
        integer i, j
        integer, allocatable :: output_sizes(:)
        real white_noise(1:num_inputs,1:num_pairs)
        call random_number(white_noise)
        inputs = [(tensor_t(real([(white_noise(j,i), j = 1,num_inputs)])), i = 1, num_pairs)]
        desired_outputs = y(inputs)
        output_sizes = [(size(desired_outputs(i)%values()),i=1,size(desired_outputs))]
        call_julienne_assert(.all. (num_outputs .equalsExpected. output_sizes))
      end block
      input_output_pairs = input_output_pair_t(inputs, desired_outputs)
      block 
        integer b
        bins = [(bin_t(num_items=num_pairs, num_bins=num_mini_batches, bin_number=b), b = 1, num_mini_batches)]
      end block

      allocate(random_numbers(2:size(input_output_pairs)))

      ! Time the full training run (all epochs, no I/O inside the timed
      ! region), repeated from the same initial network and training data
      ! so that every repetition does identical work. Median and minimum
      ! wall times are reported below.
      initial_network = trainable_network
      initial_pairs = input_output_pairs
      call system_clock(count_rate=clock_rate)
      do repetition = 1, repetitions
        trainable_network = initial_network
        input_output_pairs = initial_pairs
        call system_clock(start_count)
        block
          integer e, b
          do e = 1,num_epochs
            call random_number(random_numbers)
            call shuffle(input_output_pairs)
            mini_batches = [(mini_batch_t(input_output_pairs(bins(b)%first():bins(b)%last())), b = 1, size(bins))]
            call trainable_network%train(mini_batches, cost, adam=.true., learning_rate=1.5)
          end do
        end block
        call system_clock(end_count)
        train_times(repetition) = real(end_count - start_count, real64) / real(clock_rate, real64)
      end do
      print *,"Final cost: ", sum(cost)/size(cost)
      if (sum(cost) == -1.0_real64) error stop "unexpected training result"

      block
        integer p
#if defined _CRAYFTN || __GFORTRAN__
        type(tensor_t), allocatable :: network_outputs(:)
        network_outputs = trainable_network%infer(inputs)
#else
        associate(network_outputs => trainable_network%infer(inputs))
#endif
          print "(a,69x,a)","  Outputs", "| Desired outputs"
          do p = 1, num_pairs
            print "(6G13.5, a1, 6G13.5)",network_outputs(p)%values(),       "|", desired_outputs(p)%values()
          end do
#if defined _CRAYFTN || __GFORTRAN__
#else
        end associate
#endif
      end block

   end associate

    call output(trainable_network, final_network_file)

    write(*, "(a,i0)") "repetitions: ", repetitions
    write(*, "(a40,f9.1)") "training median wall time (s): ", median(train_times)
    write(*, "(a40,f9.1)") "training minimum wall time (s): ", minval(train_times)
    write(*,*)
    write(*,*) "Table row:"
    write(*,"(a12,1x,'&',1x,f9.1,1x,'\\\\')") "Power series", median(train_times)
    if (len_trim(table_file) > 0) then
      open (newunit=row_unit, file=table_file, position="append", status="unknown", action="write", iostat=ios)
      if (ios /= 0) error stop "cannot open table file"
      write (row_unit, "(a12,1x,'&',1x,f9.1,1x,'\\\\')") "Power series", median(train_times)
      close (row_unit)
    end if

  end block

contains

  ! Median of a set of timings
  pure function median(x) result(m)
    real(real64), intent(in) :: x(:)
    real(real64) :: m
    real(real64) :: sorted(size(x)), key
    integer :: i, j, n

    n = size(x)
    sorted = x
    do i = 2, n
      key = sorted(i)
      j = i - 1
      do while (j >= 1)
        if (sorted(j) <= key) exit
        sorted(j + 1) = sorted(j)
        j = j - 1
      end do
      sorted(j + 1) = key
    end do
    if (mod(n, 2) == 1) then
      m = sorted((n + 1) / 2)
    else
      m = 0.5_real64 * (sorted(n / 2) + sorted(n / 2 + 1))
    end if
  end function median

  subroutine output(neural_network, file_name)
    class(neural_network_t), intent(in) :: neural_network
    type(string_t), intent(in) :: file_name
    type(file_t) json_file
    json_file = neural_network%to_json()
    call json_file%write_lines(file_name)
  end subroutine

  pure function e(j,n) result(unit_vector)
    integer, intent(in) :: j, n
    integer k
    real, allocatable :: unit_vector(:)
    unit_vector = real([(merge(1,0,j==k),k=1,n)])
  end function

  function perturbed_identity_network(perturbation_magnitude) result(trainable_network)
    type(trainable_network_t) trainable_network
    real, intent(in) :: perturbation_magnitude
    integer, parameter :: n(*) = [8, 196, 196, 196, 196, 6]
    integer, parameter :: n_max = maxval(n), layers = size(n)
    integer k, l
    real, allocatable :: identity(:,:,:), w_harvest(:,:,:), b_harvest(:,:)

    identity =  reshape( [( [(e(k,n_max), k=1,n_max)], l = 1, layers-1 )], [n_max, n_max, layers-1])

    allocate(w_harvest, mold = identity)
    allocate(b_harvest(size(identity,1), size(identity,3)))

    call random_number(w_harvest)
    call random_number(b_harvest)

    associate(w => identity + perturbation_magnitude*(w_harvest-0.5)/0.5, b => perturbation_magnitude*(b_harvest-0.5)/0.5)

      trainable_network = trainable_network_t( neural_network_t( &
        nodes = n, weights = w, biases = b, metadata = &
          [string_t("Perturbed Identity"), string_t("Damian Rouson"), string_t("2023-09-23"), string_t("relu"), string_t("false")] &
      ))

    end associate
  end function

end program
