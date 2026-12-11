! Copyright (c) 2023-2025, The Regents of the University of California
! Terms of use are as specified in LICENSE.txt

#include "julienne-assert-macros.h"

program train_saturated_mixture_ratio
  !! This program trains a neural network to learn the saturated mixing ratio function of ICAR.
  use fiats_m, only : trainable_network_t, mini_batch_t, tensor_t, input_output_pair_t, shuffle
   use julienne_m, only : &
      call_julienne_assert_ &
     ,command_line_t &
     ,bin_t &
    ,csv &
     ,file_t &
    ,operator(.all.) &
    ,operator(.equalsExpected.) &
    ,string_t
  use saturated_mixing_ratio_m, only : y, T, p
  use, intrinsic :: iso_fortran_env, only : int64, real64, output_unit
  implicit none

   type(string_t) network_file
   type(command_line_t) command_line
   integer(int64) counter_start, counter_end, clock_rate
   integer :: repetition, repetitions, num_epochs
   real(real64), allocatable :: train_times(:)
   character(len=512) :: table_file
   character(len=:), allocatable :: table_file_string
   integer :: ios, row_unit

   network_file = string_t(command_line%flag_value("--output-file"))

   if (len(network_file%string())==0) then
     error stop                           new_line('') // new_line('') &
       // 'Usage:'                                     // new_line('') &
       // '  fpm run \'                                // new_line('') &
       // '  --example learn-saturated-mixing-ratio \' // new_line('') &
       // '  --compiler flang-new \'                   // new_line('') &
       // '  --flag "-O3" \'                           // new_line('') &
       // '  -- --output-file "<file-name>" [--repetitions <integer>] [--epochs <integer>] [--table-file <file-name>]' // new_line('')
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
     integer, parameter :: num_mini_batches = 7
     integer num_pairs ! number of input/output pairs

    type(mini_batch_t), allocatable :: mini_batches(:)
    type(input_output_pair_t), allocatable :: input_output_pairs(:)
    type(tensor_t), allocatable :: inputs(:), desired_outputs(:)
    type(trainable_network_t)  trainable_network, initial_network, diagnostic_network
    type(input_output_pair_t), allocatable :: initial_pairs(:), diagnostic_pairs(:)
    type(bin_t), allocatable :: bins(:)
    real, allocatable :: cost(:), diagnostic_cost(:), random_numbers(:)
     logical network_file_exists
     integer, parameter :: nodes_per_layer(*) = [2, 4, 72, 2, 1]

    call random_init(image_distinct=.true., repeatable=.true.)
    inquire(file=network_file%string(), exist=network_file_exists)

    if (network_file_exists) then
      print *,"Reading network from file " // network_file%string()
      trainable_network = trainable_network_t(file_t(network_file))
    else
      print *,"Initializing a new network"
      trainable_network = perturbed_identity_network(perturbation_magnitude=0.05, n = nodes_per_layer)
    end if
    call output(trainable_network, string_t("initial-network.json"))

    associate(num_inputs => trainable_network%num_inputs(), num_outputs => trainable_network%num_outputs())

      block
        integer i, j
        integer, allocatable :: output_sizes(:)
        inputs = [( [(tensor_t([T(i), p(j)]), j=1,size(p))], i = 1,size(T))]
        num_pairs = size(inputs)
        associate(inputs_tensor_array_complete => num_pairs .equalsExpected. size(T)*size(p))
          call_julienne_assert(inputs_tensor_array_complete)
        end associate
        desired_outputs = y(inputs)
        output_sizes = [(size(desired_outputs(i)%values()),i=1,size(desired_outputs))]
        call_julienne_assert(.all. (num_outputs .equalsExpected. output_sizes))
      end block

      input_output_pairs = input_output_pair_t(inputs, desired_outputs)

      block 
        integer b
        bins = [(bin_t(num_items=num_pairs, num_bins=num_mini_batches, bin_number=b), b = 1, num_mini_batches)]
      end block

      block
        integer e, b, plot_unit
        real cumulative_clock_time
        integer, parameter :: diagnostics_print_interval = 1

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
           call system_clock(counter_start)
           do e = 1, num_epochs
             call random_number(random_numbers)
             call shuffle(input_output_pairs)
             mini_batches = [(mini_batch_t(input_output_pairs(bins(b)%first():bins(b)%last())), b = 1, size(bins))]
             call trainable_network%train(mini_batches, cost, adam=.true., learning_rate=1.5)
           end do
           call system_clock(counter_end)
           train_times(repetition) = real(counter_end - counter_start, real64) / real(clock_rate, real64)
         end do
         ! Diagnostics pass (outside the timed region): repeat one training run
         ! from the same initial network, recording the cost every
         ! diagnostics_print_interval epochs to cost.plt for plotting.
         ! Work on separate copies so the timed run's final network, cost and
         ! random-number stream (compared against the Enzyme branch) are
         ! unaffected.
         diagnostic_network = initial_network
         diagnostic_pairs = initial_pairs
         open(newunit=plot_unit, file="cost.plt", status="replace", action="write")
         write(plot_unit,*) "        Epoch | Cost Function| System_Clock | Nodes per Layer"
         print *, "        Epoch | Cost Function| System_Clock | Nodes per Layer"
         cumulative_clock_time = 0.
         do e = 1, num_epochs
           call random_number(random_numbers)
           call shuffle(diagnostic_pairs)
           mini_batches = [(mini_batch_t(diagnostic_pairs(bins(b)%first():bins(b)%last())), b = 1, size(bins))]
           call system_clock(counter_start)
           call diagnostic_network%train(mini_batches, diagnostic_cost, adam=.true., learning_rate=1.5)
           call system_clock(counter_end)
           cumulative_clock_time = cumulative_clock_time + real(counter_end - counter_start) / real(clock_rate)
           if (mod(e, diagnostics_print_interval)==0 .or. e==1 .or. e==num_epochs) &
             call print_diagnostics(plot_unit, e, sum(diagnostic_cost)/size(diagnostic_cost), cumulative_clock_time, nodes_per_layer)
         end do
         close(plot_unit)

         print *, "Final cost: ", sum(cost)/size(cost)
         if (sum(cost) == -1.0_real64) error stop "unexpected training result"

         write(*, "(a,i0)") "repetitions: ", repetitions
         write(*, "(a40,f9.1)") "training median wall time (s): ", median(train_times)
         write(*, "(a40,f9.1)") "training minimum wall time (s): ", minval(train_times)
         write(*,*)
         write(*,*) "Table row:"
         write(*,"(a10,1x,'&',1x,f9.1,1x,'\\\\')") "Surrogate", median(train_times)
         if (len_trim(table_file) > 0) then
           open (newunit=row_unit, file=table_file, position="append", status="unknown", action="write", iostat=ios)
           if (ios /= 0) error stop "cannot open table file"
           write (row_unit, "(a10,1x,'&',1x,f9.1,1x,'\\\\')") "Surrogate", median(train_times)
           close (row_unit)
         end if

        report_network_performance: &
        block
          integer p
#if defined _CRAYFTN || __GFORTRAN__
          type(tensor_t), allocatable :: network_outputs(:)
          network_outputs = trainable_network%infer(inputs)
#else
          associate(network_outputs => trainable_network%infer(inputs))
#endif
            print *,"Inputs (normalized)          | Outputs      | Desired outputs"
            do p = 1, num_pairs
              print "(4(G13.5,2x))", inputs(p)%values(), network_outputs(p)%values(), desired_outputs(p)%values()
            end do
#if defined _CRAYFTN || __GFORTRAN__
#else
          end associate
#endif
        end block report_network_performance

      end block

   end associate

   call output(trainable_network, network_file)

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

  subroutine print_diagnostics(plot_file_unit, epoch, cost, clock, nodes)
    integer, intent(in) :: plot_file_unit, epoch, nodes(:)
    real, intent(in) :: cost, clock

    write(unit=output_unit, fmt='(3(g13.5,2x))', advance='no') epoch, cost, clock
    write(unit=output_unit, fmt=csv) nodes
    write(unit=plot_file_unit, fmt='(3(g13.5,2x))', advance='no') epoch, cost, clock
    write(unit=plot_file_unit, fmt=csv) nodes
  end subroutine

  subroutine output(trainable_network, file_name)
    type(trainable_network_t), intent(in) :: trainable_network
    type(string_t), intent(in) :: file_name
    type(file_t) json_file
    json_file = trainable_network%to_json()
    call json_file%write_lines(file_name)
  end subroutine

  pure function e(j,n) result(unit_vector)
    integer, intent(in) :: j, n
    integer k
    real, allocatable :: unit_vector(:)
    unit_vector = real([(merge(1,0,j==k),k=1,n)])
  end function

  function perturbed_identity_network(perturbation_magnitude, n) result(trainable_network)
    type(trainable_network_t) trainable_network
    real, intent(in) :: perturbation_magnitude
    integer, intent(in)  :: n(:)
    integer k, l
    real, allocatable :: identity(:,:,:), w_harvest(:,:,:), b_harvest(:,:)

    associate(n_max => maxval(n), layers => size(n))
      identity =  reshape( [( [(e(k,n_max), k=1,n_max)], l = 1, layers-1 )], [n_max, n_max, layers-1])

      allocate(w_harvest, mold = identity)
      allocate(b_harvest(size(identity,1), size(identity,3)))

      call random_number(w_harvest)
      call random_number(b_harvest)

      associate(w => identity + perturbation_magnitude*(w_harvest-0.5)/0.5, b => perturbation_magnitude*(b_harvest-0.5)/0.5)
        trainable_network = trainable_network_t(nodes=n, weights=w, biases=b, &
          metadata=[string_t("Saturated Mixing Ratio"),string_t("Rouson"),string_t("20241013"),string_t("relu"),string_t("false")] &
        )
      end associate
    end associate
  end function

end program
